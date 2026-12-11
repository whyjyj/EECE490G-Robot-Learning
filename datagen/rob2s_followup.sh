#!/bin/bash
# Follow-up evals of one run (coordinator request, 12-08 23:30), in this order:
#   (1) S11 bench groups nominal + calibration + proprio (seed 20261203, 20 episodes, s11cmp ours tree)
#   (2) set B and set C (official script, no snap, replan 20)   (3) perturbed set F (seed 42)
# The run folder must be in /path/to/data/checkpoints. Inside a Slurm job give GPU 0.
# Usage: rob2s_followup.sh RUN GPU [nobench|benchonly]      Bench: /path/to/data/s11cmp/results/robust_RUN
RUN=$1; GPU=$2; MODE=${3:-}
C=/path/to/data/checkpoints; D=/path/to/EECE490G-Robot-Learning/datagen; R=/path/to/data/s11cmp/results; N=$C/${RUN}_nosnap_r20
cd $D
[ "$MODE" = benchonly ] || bash eval_replan_official.sh $RUN $GPU 20 "8101"     # makes RUN_nosnap_r20 first; seed 8101 of set B
CONDS=nominal,front_shift,front_shift16,front_shift24,front_rot,front_rot6,front_rot10,state_noise,state_noise03,state_bias,state_bias05,state_bias10
[ "$MODE" = nobench ] || ( cd /path/to/data/s11cmp/ours/RL_project && MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1 \
  ~/EECE490G-Robot-Learning/.venv/bin/python tools/eval_robust.py --ckpt-dir $N --seed 20261203 --episodes 20 --conds $CONDS --gpus $GPU \
  --procs-per-gpu 8 --out $R/robust_$RUN > $R/robust_$RUN.log 2>&1 )
echo "bench done $(TZ=Asia/Seoul date '+%F %T')"
[ "$MODE" = benchonly ] && exit 0
bash eval_replan_official.sh $RUN $GPU 20 "8202 8303 8404 8505 8606 8707 8808"
echo "set B+C done $(TZ=Asia/Seoul date '+%F %T')"
bash eval_perturbed_run.sh $RUN $GPU "F"
echo "set F done $(TZ=Asia/Seoul date '+%F %T')"
