#!/bin/bash
# Third team model g_tr9 (class act_g3) on our tests (coordinator request, 12-08). Runs only in the copy
# /path/to/data/team_eunha/RL_project (its own model.py; fixed files equal to ours) + datagen/eval_perturbed.py.
# Results and logs: /path/to/data/team_eunha/results
# Usage: g3cmp.sh JOB GPU      JOB = perturbed | bench | toolkit
JOB=$1; GPU=$2
B=/path/to/data/team_eunha; R=$B/results; PY=~/EECE490G-Robot-Learning/.venv/bin/python; CK=$B/checkpoint/g_tr9
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
cd $B/RL_project
case $JOB in
  perturbed)   # our perturbed sets A-F, seed 42
    for K in A B C D E F; do
      L=$R/perturbed${K}_g_tr9_seed42.log; [ -f $L ] && grep -q Average $L && continue
      $PY ../datagen/eval_perturbed.py --perturb $K --ckpt-dir $CK --seed 42 > $L 2> ${L%.log}.err &
    done; wait ;;
  bench)       # the S11 bench, same seed and conditions as job 4
    $PY tools/eval_robust.py --ckpt-dir $CK --seed 20261203 --episodes 20 --conds all --gpus $GPU \
      --procs-per-gpu ${3:-8} --out $R/robust_g_tr9 > $R/robust_g_tr9.log 2>&1 ;;
  toolkit)     # the first teammate toolkit, 23 conditions, seed 1234
    P1="clean light_dim light_bright light_warm light_side cam_shift_2cm cam_shift_5cm cam_aim_3cm"
    P2="cam_fov wrist_mount floor_tint object_shade distractors img_noise img_lowres occlusion"
    P3="state_noise action_delay_1 action_delay_2 action_noise cube_friction_low cube_heavy arm_gain_low"
    i=0; for P in "$P1" "$P2" "$P3"; do i=$((i+1))
      $PY tools/robust_eval.py --ckpt-dir $CK --seed 1234 --episodes 20 --procs 4 --conditions $P --tag part$i \
        --out $R/toolkit > $R/toolkit_g_tr9_part$i.log 2>&1 &
    done; wait ;;
esac
echo "finished $JOB"
