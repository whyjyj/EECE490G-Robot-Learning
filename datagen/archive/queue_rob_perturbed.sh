#!/bin/bash
# Robustness queue on one GPU (coordinator request, 2026-12-05): perturbed sets A-D (seed 42, replan 20, no snap)
# on the rob run, then on the rob_imnet run, then set B seeds of the rob run. The four sets of one run run in parallel.
# Usage: queue_rob_perturbed.sh GPU      Logs: logs/eval_perturbed{A..D}_RUN_nosnap_r20_seed42.log, logs/eval_RUN_nosnap_r20_seedS.log
GPU=$1
C=/path/to/data/checkpoints; D=/path/to/EECE490G-Robot-Learning/datagen
B=_200_t4pose_t9rule300_near_rec5_rec6t9_ep27_s1_server
ROB=act_plus_d256_cos_rob${B/server/serverC}; IMN=act_plus_d256_cos_rob_imnet${B/server/serverC}
mkdir_r20() {   # RUN -> C/RUN_nosnap_r20 (links to the weights; config.json with grip_snap false, replan_every 20)
  N=$C/${1}_nosnap_r20
  [ -d $N ] && return
  mkdir $N
  for f in weights.safetensors normalization.npz vocab.json; do ln -s $C/$1/$f $N/$f; done
  $D/../.venv/bin/python -c "import json; c=json.load(open('$C/$1/config.json')); c['model_kwargs']['grip_snap']=False; c['model_kwargs']['replan_every']=20; json.dump(c,open('$N/config.json','w'),indent=2)"
}
cd $D/../RL_project
for R in $ROB $IMN; do
  mkdir_r20 $R
  for K in A B C D; do
    L=$D/logs/eval_perturbed${K}_${R}_nosnap_r20_seed42.log
    [ -f $L ] && grep -q Average $L && continue
    CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU PYTHONUNBUFFERED=1 ../.venv/bin/python ../datagen/eval_perturbed.py --perturb $K --ckpt-dir $C/${R}_nosnap_r20 --seed 42 > $L 2> ${L%.log}.err &
  done; wait
done
bash $D/eval_replan_official.sh $ROB $GPU 20 "8101 8202 8303 8404"
touch $D/logs/.queue_rob_perturbed_finished
