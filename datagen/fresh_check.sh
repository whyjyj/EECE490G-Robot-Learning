#!/bin/bash
# Offline check of the submission package in a fresh folder (only course files + team06/model.py + team06/checkpoint).
# Runs the official evaluate_multitask.py with no network settings. Usage: fresh_check.sh SEED GPU
# Log: /path/to/data/fresh_s4/eval_seedSEED.log
S=$1; G=$2; F=/path/to/data/fresh_s4
cd $F
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY -u PYTHONPATH \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME=$F/.no_torch_home \
  CUDA_VISIBLE_DEVICES=$G MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$G PYTHONUNBUFFERED=1 \
  ~/EECE490G-Robot-Learning/.venv/bin/python evaluate_multitask.py --ckpt-dir checkpoint --seed $S > eval_seed$S.log 2> eval_seed$S.err
echo "finished seed $S"
