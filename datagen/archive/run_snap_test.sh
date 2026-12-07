#!/bin/bash
# Coordinator 12-03 08:30: snap test on rec5, official script, four seeds, replan 10 and 20. Information for the snap decision of the user.
# It waits for the R0 seed 1 and near evaluations (tmux r14-r0s1, r13-near). Logs: logs/eval_RUN_snap_r20_seedS.log and logs/eval_RUN_seedS.log (snap, replan 10).
RUN=${1:-act_plus_d256_200_t4pose_t9rule300_rec5_ep27}; GPU=${2:-4}
C=/path/to/data/checkpoints; N=$C/${RUN}_snap_r20
while tmux has-session -t =r14-r0s1 2>/dev/null || tmux has-session -t =r13-near 2>/dev/null; do sleep 60; done
cd /path/to/EECE490G-Robot-Learning/RL_project
if [ ! -d $N ]; then
  mkdir $N
  for f in weights.safetensors normalization.npz vocab.json; do ln -s $C/$RUN/$f $N/$f; done
  ../.venv/bin/python -c "import json; c=json.load(open('$C/$RUN/config.json')); assert c['model_kwargs']['grip_snap'] is True; c['model_kwargs']['replan_every']=20; json.dump(c,open('$N/config.json','w'),indent=2)"
fi
ev() { CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU PYTHONUNBUFFERED=1 ../.venv/bin/python evaluate_multitask.py --ckpt-dir $1 --seed $2 > $3 2> ${3%.log}.err; }
for S in 42 101 202 303; do ev $N $S ../datagen/logs/eval_${RUN}_snap_r20_seed$S.log & done; wait
for S in 202 303; do L=../datagen/logs/eval_${RUN}_seed$S.log; [ -f $L ] && grep -q Average $L || ev $C/$RUN $S $L & done; wait
cd ../datagen
for K in "" _snap_r20; do echo "snap replan ${K:-10}"; for S in 42 101 202 303; do echo "$S $(grep -ao '[0-9]*/50 succeeded' logs/eval_${RUN}${K}_seed$S.log | cut -d/ -f1 | tr '\n' ' ')"; done; done > logs/report_snap_$RUN.txt
