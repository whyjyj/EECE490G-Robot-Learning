#!/bin/bash
# Runs a teammate's robustness toolkit (tools/robust_eval.py) on one checkpoint, split into 3 parts on 3 GPUs.
# The toolkit runs in a separate copy of the code tree (/path/to/data/robust_tree/RL_project), because it writes
# a temporary scene file under its root. No fixed file changes. Results: /path/to/data/robust_tree/results/*.json
# Usage: robust_toolkit_run.sh RUN "GPU1 GPU2 GPU3"     (RUN is a checkpoint name; the _nosnap_r20 folder is used)
RUN=$1; GPUS=($2)
C=/path/to/data/checkpoints; T=/path/to/data/robust_tree; N=$C/${RUN}_nosnap_r20
[ -f $N/config.json ] || { echo "missing $N"; exit 1; }
P1="clean light_dim light_bright light_warm light_side cam_shift_2cm cam_shift_5cm cam_aim_3cm"
P2="cam_fov wrist_mount floor_tint object_shade distractors img_noise img_lowres occlusion"
P3="state_noise action_delay_1 action_delay_2 action_noise cube_friction_low cube_heavy arm_gain_low"
cd $T/RL_project
i=0
for P in "$P1" "$P2" "$P3"; do
  G=${GPUS[$i]}; i=$((i+1))
  L=$T/results/log_${RUN}_part$i.txt
  CUDA_VISIBLE_DEVICES=$G MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$G PYTHONUNBUFFERED=1 ~/EECE490G-Robot-Learning/.venv/bin/python tools/robust_eval.py \
    --ckpt-dir $N --seed 1234 --episodes 20 --procs 4 --conditions $P --tag part$i --out $T/results > $L 2>&1 &
done
wait
echo "finished $RUN"
