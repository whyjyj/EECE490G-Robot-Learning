#!/bin/bash
# Perturbed sets of eval_perturbed.py for one run (seed 42, replan 20, no snap); the sets run in parallel on one GPU.
# It makes RUN_nosnap_r20 (links to the weights; config.json with grip_snap false, replan_every 20) if it does not exist.
# Usage: eval_perturbed_run.sh RUN GPU "SETS"      Logs: logs/eval_perturbedK_RUN_nosnap_r20_seed42.log
RUN=$1; GPU=$2; SETS=$3
C=/path/to/data/checkpoints; D=/path/to/EECE490G-Robot-Learning/datagen; N=$C/${RUN}_nosnap_r20
cd $D/../RL_project
if [ ! -d $N ]; then
  mkdir $N
  for f in weights.safetensors normalization.npz vocab.json; do ln -s $C/$RUN/$f $N/$f; done
  ../.venv/bin/python -c "import json; c=json.load(open('$C/$RUN/config.json')); c['model_kwargs']['grip_snap']=False; c['model_kwargs']['replan_every']=20; json.dump(c,open('$N/config.json','w'),indent=2)"
fi
for K in $SETS; do
  L=$D/logs/eval_perturbed${K}_${RUN}_nosnap_r20_seed42.log
  [ -f $L ] && grep -q Average $L && continue
  CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU PYTHONUNBUFFERED=1 ../.venv/bin/python ../datagen/eval_perturbed.py --perturb $K --ckpt-dir $N --seed 42 > $L 2> ${L%.log}.err &
done; wait
