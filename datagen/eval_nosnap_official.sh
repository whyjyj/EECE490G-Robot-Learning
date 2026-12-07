#!/bin/bash
# Official evaluate_multitask.py at the submission setting (replan 10, no in-model snap) for one ACTPlus run.
# It makes RUN_nosnap (links to the weights, config.json with model_kwargs.grip_snap false) if it does not exist.
# Usage: eval_nosnap_official.sh RUN GPU "SEEDS"      Logs: logs/eval_RUN_nosnap_seedS.log
RUN=$1; GPU=$2; SEEDS=$3
C=/path/to/data/checkpoints; N=$C/${RUN}_nosnap
cd /path/to/EECE490G-Robot-Learning/RL_project
if [ ! -d $N ]; then
  mkdir $N
  for f in weights.safetensors normalization.npz vocab.json; do ln -s $C/$RUN/$f $N/$f; done
  ../.venv/bin/python -c "import json,sys; c=json.load(open('$C/$RUN/config.json')); c['model_kwargs']['grip_snap']=False; json.dump(c,open('$N/config.json','w'),indent=2)"
fi
for S in $SEEDS; do
  L=../datagen/logs/eval_${RUN}_nosnap_seed$S.log
  [ -f $L ] && grep -q Average $L && continue
  CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU PYTHONUNBUFFERED=1 ../.venv/bin/python evaluate_multitask.py --ckpt-dir $N --seed $S > $L 2> ${L%.log}.err
done
