#!/bin/bash
# Official evaluate_multitask.py without the snap at replan_every K for one ACTPlus run, the given seeds in parallel (one process each).
# It makes RUN_nosnap_rK (links to the weights; config.json with grip_snap false and replan_every K). No fixed file changes.
# Usage: eval_replan_official.sh RUN GPU K "SEEDS"      Logs: logs/eval_RUN_nosnap_rK_seedS.log     Table: replan_official_table.py RUN ...
RUN=$1; GPU=$2; K=$3; SEEDS=${4:-"42 101 202 303"}
C=/path/to/data/checkpoints; N=$C/${RUN}_nosnap_r$K
cd /path/to/EECE490G-Robot-Learning/RL_project
if [ ! -d $N ]; then
  mkdir $N
  for f in weights.safetensors normalization.npz vocab.json; do ln -s $C/$RUN/$f $N/$f; done
  ../.venv/bin/python -c "import json; c=json.load(open('$C/$RUN/config.json')); c['model_kwargs']['grip_snap']=False; c['model_kwargs']['replan_every']=$K; json.dump(c,open('$N/config.json','w'),indent=2)"
fi
for S in $SEEDS; do
  L=../datagen/logs/eval_${RUN}_nosnap_r${K}_seed$S.log
  [ -f $L ] && grep -q Average $L && continue
  CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU PYTHONUNBUFFERED=1 ../.venv/bin/python evaluate_multitask.py --ckpt-dir $N --seed $S > $L 2> ${L%.log}.err &
done; wait
