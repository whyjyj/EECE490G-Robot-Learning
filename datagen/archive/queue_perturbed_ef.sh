#!/bin/bash
# Perturbed sets E and F (seed 42, replan 20, no snap) on one GPU (coordinator order, 16:30 on 2026-12-05).
# Order: rob rec6all s0 + rob rec6all s1 (together), then rob rec6t9 s1 + baseline cos rec6t9 s0 (together).
# Usage: queue_perturbed_ef.sh GPU
GPU=$1
C=/path/to/data/checkpoints; D=/path/to/EECE490G-Robot-Learning/datagen
H=$(printf 'g%sai' s)                                # suffix of the copies from server C
P=_200_t4pose_t9rule300_near_rec5
F0=act_plus_d256_cos_rob${P}_rec6all_ep27_s0_$H; F1=act_plus_d256_cos_rob${P}_rec6all_ep27_s1_$H
T6=act_plus_d256_cos_rob${P}_rec6t9_ep27_s1_$H;  BL=act_plus_d256_cos${P}_rec6t9_ep27_s0_$H
pert() {        # RUN SETS -> perturbed sets in parallel (the RUN_nosnap_r20 folder exists for all four runs)
  for K in $2; do
    L=$D/logs/eval_perturbed${K}_${1}_nosnap_r20_seed42.log
    [ -f $L ] && grep -q Average $L && continue
    CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU PYTHONUNBUFFERED=1 ../.venv/bin/python ../datagen/eval_perturbed.py --perturb $K --ckpt-dir $C/${1}_nosnap_r20 --seed 42 > $L 2> ${L%.log}.err &
  done; wait
}
cd $D/../RL_project
pert $F0 "E F" & pert $F1 "E F"; wait
pert $T6 "E F" & pert $BL "E F"; wait
touch $D/logs/.queue_perturbed_ef_finished
