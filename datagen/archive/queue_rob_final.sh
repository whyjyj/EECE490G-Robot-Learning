#!/bin/bash
# Robustness and set B queue on one GPU (coordinator order, 13:55 on 2026-12-05). Replaces queue_rob_perturbed.sh.
# Steps: (0) perturbed C, D of rob rec6t9 s1 (beside step 1); (1) set B rob full s0; (2) set B rob rec6t9 s1;
# (3) set B rob full s1; (4) perturbed A-D rob full s0; (5) perturbed A-D rob_imnet rec6t9 s1.
# Seed 42 for the perturbed sets; replan 20 and no snap everywhere. Finished logs are skipped.
# Usage: queue_rob_final.sh GPU
GPU=$1
C=/path/to/data/checkpoints; D=/path/to/EECE490G-Robot-Learning/datagen
H=$(printf 'g%sai' s)                                # suffix of the copies from server C
T6=act_plus_d256_cos_rob_200_t4pose_t9rule300_near_rec5_rec6t9_ep27_s1_$H
F0=act_plus_d256_cos_rob_200_t4pose_t9rule300_near_rec5_rec6all_ep27_s0_$H
F1=act_plus_d256_cos_rob_200_t4pose_t9rule300_near_rec5_rec6all_ep27_s1_$H
IM=act_plus_d256_cos_rob_imnet_200_t4pose_t9rule300_near_rec5_rec6t9_ep27_s1_$H
mkdir_r20() {   # RUN -> C/RUN_nosnap_r20 (links to the weights; config.json with grip_snap false, replan_every 20)
  N=$C/${1}_nosnap_r20
  [ -d $N ] && return
  mkdir $N
  for f in weights.safetensors normalization.npz vocab.json; do ln -s $C/$1/$f $N/$f; done
  $D/../.venv/bin/python -c "import json; c=json.load(open('$C/$1/config.json')); c['model_kwargs']['grip_snap']=False; c['model_kwargs']['replan_every']=20; json.dump(c,open('$N/config.json','w'),indent=2)"
}
pert() {        # RUN SETS -> perturbed sets in parallel, waits for them
  mkdir_r20 $1
  for K in $2; do
    L=$D/logs/eval_perturbed${K}_${1}_nosnap_r20_seed42.log
    [ -f $L ] && grep -q Average $L && continue
    CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU PYTHONUNBUFFERED=1 ../.venv/bin/python ../datagen/eval_perturbed.py --perturb $K --ckpt-dir $C/${1}_nosnap_r20 --seed 42 > $L 2> ${L%.log}.err &
  done; wait
}
setb() { bash $D/eval_replan_official.sh $1 $GPU 20 "8101 8202 8303 8404"; }
cd $D/../RL_project
pert $T6 "C D" & setb $F0; wait
setb $T6
setb $F1
pert $F0 "A B C D"
pert $IM "A B C D"
touch $D/logs/.queue_rob_final_finished
