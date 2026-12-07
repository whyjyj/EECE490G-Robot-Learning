#!/bin/bash
# Held-out check: official evaluate_multitask.py on one seed with the submission inference setting (replan_every 10, grip_snap false).
# It makes CKPT_nosnap (links to the weight files, config.json with "grip_snap": false) and evaluates that folder.
# Usage: eval_heldout.sh RUN GPU [SEED 9001]      Log: logs/eval_RUN_nosnap_seedS.log
RUN=$1; GPU=$2; S=${3:-9001}
C=/path/to/data/checkpoints; D=$C/${RUN}_nosnap; L=/path/to/EECE490G-Robot-Learning/datagen/logs
if [ ! -d $D ]; then
  mkdir $D && for f in weights.safetensors normalization.npz vocab.json; do ln -s $C/$RUN/$f $D/$f; done
  /path/to/EECE490G-Robot-Learning/.venv/bin/python - "$C/$RUN/config.json" "$D/config.json" <<'P'
import json, sys
c = json.load(open(sys.argv[1])); assert c["model_kwargs"]["grip_snap"] is True and c["model_kwargs"]["replan_every"] == 10
c["model_kwargs"]["grip_snap"] = False
json.dump(c, open(sys.argv[2], "w"), indent=2, ensure_ascii=False)
P
fi
cd /path/to/EECE490G-Robot-Learning/RL_project
CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU PYTHONUNBUFFERED=1 ../.venv/bin/python evaluate_multitask.py \
    --ckpt-dir $D --seed $S > $L/eval_${RUN}_nosnap_seed$S.log 2> $L/eval_${RUN}_nosnap_seed$S.err
