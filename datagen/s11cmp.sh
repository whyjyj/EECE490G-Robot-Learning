#!/bin/bash
# Comparison with the teammate model S11 (coordinator request, 12-07). Runs in tree copies under /path/to/data/s11cmp:
#   ours/RL_project   = copy of our tree + the S11 team tools (eval_robust, eval_scenes, time_inference)
#   theirs/RL_project = copy of the S11 team tree (their model.py) + robust_eval.py of the first teammate toolkit
# No fixed file changes. Results and logs: /path/to/data/s11cmp/results
# Usage: s11cmp.sh JOB GPU      JOB = s11_official | ours_scenes | ours_robust | s11_perturbed | s11_toolkit | ours_time
JOB=$1; GPU=$2
B=/path/to/data/s11cmp; R=$B/results; PY=~/EECE490G-Robot-Learning/.venv/bin/python
OURS=/path/to/data/checkpoints/act_plus_d256_cos_rob2_200_t4pose_t9rule300_near_rec5_rec6all_n9d_ep27_s4_k14_nosnap_r20
S11=/path/to/data/team_s11/hf_actplus
SF=$B/theirs/RL_project/logs
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1
case $JOB in
  s11_official)   # S11 on our seeds: 42, set B, set C (official script)
    cd $B/theirs/RL_project
    for S in 42 8101 8202 8303 8404 8505 8606 8707 8808; do
      L=$R/official_s11_seed$S.log; [ -f $L ] && grep -q Average $L && continue
      $PY evaluate_multitask.py --ckpt-dir $S11 --seed $S > $L 2> ${L%.log}.err &
    done; wait ;;
  ours_scenes)    # our model on the S11 hard-scene lists
    cd $B/ours/RL_project
    for G in big mid rand; do
      $PY tools/eval_scenes.py --ckpt-dir $OURS --seed-file $SF/x_gate_$G.json --gpus $GPU --procs-per-gpu ${3:-3} \
        --out $R/scenes_ours_$G > $R/scenes_ours_$G.log 2>&1 &
    done; wait ;;
  ours_robust)    # our model on the S11 robustness bench (59 conditions)
    cd $B/ours/RL_project
    $PY tools/eval_robust.py --ckpt-dir $OURS --seed 20261203 --episodes 20 --conds all --gpus $GPU \
      --procs-per-gpu ${3:-8} --out $R/robust_ours > $R/robust_ours.log 2>&1 ;;
  s11_perturbed)  # S11 on our perturbed sets A-F (seed 42)
    cd $B/theirs/RL_project
    for K in A B C D E F; do
      L=$R/perturbed${K}_s11_seed42.log; [ -f $L ] && grep -q Average $L && continue
      $PY ../datagen/eval_perturbed.py --perturb $K --ckpt-dir $S11 --seed 42 > $L 2> ${L%.log}.err &
    done; wait ;;
  s11_toolkit)    # S11 on the first teammate toolkit (23 conditions, seed 1234), 3 parts on one GPU
    cd $B/theirs/RL_project
    P1="clean light_dim light_bright light_warm light_side cam_shift_2cm cam_shift_5cm cam_aim_3cm"
    P2="cam_fov wrist_mount floor_tint object_shade distractors img_noise img_lowres occlusion"
    P3="state_noise action_delay_1 action_delay_2 action_noise cube_friction_low cube_heavy arm_gain_low"
    i=0; for P in "$P1" "$P2" "$P3"; do i=$((i+1))
      $PY tools/robust_eval.py --ckpt-dir $S11 --seed 1234 --episodes 20 --procs 4 --conditions $P --tag part$i \
        --out $R/toolkit > $R/toolkit_s11_part$i.log 2>&1 &
    done; wait ;;
  ours_time)
    cd $B/ours/RL_project
    $PY tools/time_inference.py --ckpt-dir $OURS --device cuda > $R/time_ours.log 2>&1
    cd $B/theirs/RL_project
    $PY tools/time_inference.py --ckpt-dir $S11 --device cuda > $R/time_s11.log 2>&1 ;;
esac
echo "finished $JOB"
