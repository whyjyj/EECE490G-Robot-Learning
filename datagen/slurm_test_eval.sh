#!/bin/bash
# One-time test of EGL rendering and the checkpoint path inside a Slurm job: 2 episodes per task, seed 101, GPU 0.
# Submit: sbatch -J slurm_test_eval -c 4 slurm_run.sbatch bash slurm_test_eval.sh
R=/path/to/data/checkpoints/act_plus_d256_cos_rob2_200_t4pose_t9rule300_near_rec5_rec6all_n9d_ep27_s4_k14_nosnap_r20
cd /path/to/EECE490G-Robot-Learning/RL_project || exit 1
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONUNBUFFERED=1 ../.venv/bin/python evaluate_multitask.py \
    --ckpt-dir "$R" --seed 101 --episodes 2 --out /path/to/data/slurm_test_videos
